# Decision verification for hybrid classifiers

The example takes an enclosure of the encoding angles and tests whether the reference class outscores every rival throughout that region. An independent checker replays a decision trace or a subdivision proof. The existing Streamlit application and CLI evaluate distributional bounds separately.

[Reproduce the tables and figures](../docs/reproduction.md) · [Try the notebook](https://colab.research.google.com/github/flavjoxhelollari/verihyq/blob/main/examples/VeriHyQ.ipynb) · [Checkpoint audits](../docs/checkpoints.md)

## Quick start

Run these commands from the repository root with Python 3.11 or 3.12. A clean virtual environment is recommended. No checkpoint download or IBM account is needed.

```sh
cd review
python -m pip install -r requirements.txt
python checks.py
python example.py
python verihyq_decision_checker.py example_trace.json
```

An input radius of 0.275 gives an angle radius of 1.1. The direct Circuit bound is inconclusive. Subdivision gives a proof with 12 leaves. In this example the fidelity bound is already positive at the anchor.

## Inspect the proof

The example uses the map $a(x) = 4(x-x_0)$ centered at $x_0=(0.5,0.5)$. The encoder's operator norm is 4. For each rival $j$, the verifier bounds the gap $\ell_y(x)-\ell_j(x)$ throughout the supplied angle region. The independent checker accepts a positive decision only when every rival gap has a strictly positive lower bound.

The output `Verified Certified` means that the checker accepted the trace and the bound proves the label. A valid trace can also say `Inconclusive`. An angle reversal needs a valid input witness before it establishes a pixel-level counterexample.

## What is checked

- `verihyq_decision.py` computes score bounds for product rotations, a fixed circuit and an affine readout of Pauli Z expectations. Its G, P and C families represent geometry, the earlier circuit rules and the full circuit rules. Use `split_rule="widest"` for widest-coordinate subdivision. The default branching heuristic is influence based.
- `fidelity.py` supplies the single-rival fidelity lower bound for a symmetric box intersected with a ball. For the initial asymmetric box use the maximum of the two half-widths in each coordinate. Pass `evaluator=fidelity_evaluator` to `split_verify` for a separate fidelity search.
- `verihyq_decision_checker.py` recomputes the allowances recorded in Circuit proofs using rational and interval arithmetic. It checks the rival list, claimed bounds, coverage of the root region and validity of the subdivision. Simulator outputs, derivative bounds and the enclosure are imported premises. The checker does not reconstruct a trained model from a trace or validate a raw input enclosure independently.
- `Verified` records a consistent derivation. Only a `Certified` verdict proves strict separation from every rival. The mathematical test requires a positive margin. The experiments counted lower margins above 1e-8. This tolerance does not bound the error in supplied constants.
- An angle witness refutes the claim over the angle region. An input counterexample requires a valid input in the perturbation ball. An exhausted budget leaves the result unresolved.

## Figures

[Classifier and verification framework](figures/overview_of_verihyq.pdf) · [Proof rules](figures/relational_proof_architecture.pdf) · [Subdivision by evaluation budget](figures/pca_subdivision.pdf) · [Scaling by radius](figures/scaling_by_radius.pdf)

## Reproduce the paper comparisons

From the repository root, run `python review/reproduce.py`. The [reproduction guide](../docs/reproduction.md) describes the CSV files, image groups, evaluation caps, confidence intervals and the scope of the public evidence.
