# Reproducing the verification results

[Repository](../README.md) · [Open in Colab](https://colab.research.google.com/github/flavjoxhelollari/verihyq/blob/main/examples/VeriHyQ.ipynb) · [Decision proof example](../review/README.md)

Run these commands from the repository root using a clean Python environment.

```sh
python -m pip install -r review/requirements.txt
python review/reproduce.py --out reproduction
```

The script runs the decision checks, generates a new two-qubit proof and invokes the independent checker in a separate Python process. It then reads the public result records, recomputes the summaries and writes the figures. No model is trained and no hardware job is submitted. Use a fresh output directory to keep previous runs separate.

| Output | Interpretation |
|:--|:--|
| `example_trace.json` | Generated subdivision proof. Replay it with `python review/verihyq_decision_checker.py reproduction/example_trace.json`. |
| `matched.csv` | Tables 4 and 5. Geometry, Fidelity and Circuit counts for four-qubit models, confirmed input flips and unresolved cases. |
| `paired.csv` | Matched Circuit and Fidelity counts, cases certified by only one method, percentage-point gains and paired 95% intervals. |
| `inputs.json` | SHA-256 hashes of the four input CSV files. |
| `pca_subdivision.pdf` and `.png` | Figure 3. Certified counts at caps of 1, 64, 256, 1,024 and 4,096 evaluations. |
| `scaling_by_radius.pdf` and `.png` | Figure 5. Certified accuracy at radii 0.1 and 0.5 with a cap of 256 boxes. |
| `overview_of_verihyq.pdf` and `relational_proof_architecture.pdf` | The original framework diagram is copied unchanged. The proof diagram is rendered from its source. |

### Four-qubit comparisons

Each row refers to the same 80 images evaluated with five trained checkpoints. The binary tasks are MNIST digits 3 and 8 and Fashion-MNIST classes 0 and 6. The pixel radius is 0.5 on inputs in [0, 1]. The subdivision analysis on set C was retrospective.

| Encoder | Task | Correct | Certified by Circuit | Confirmed pixel flips | Open |
|:--|:--|--:|--:|--:|--:|
| Learned | MNIST | 388 | 187 | 59 | 142 |
| Learned | Fashion-MNIST | 321 | 158 | 105 | 58 |
| PCA | MNIST | 354 | 318 | 22 | 14 |
| PCA | Fashion-MNIST | 307 | 278 | 24 | 5 |

The last three columns partition the initially correct predictions at the 4,096 evaluation cap. A flip requires a valid perturbed input. An angle witness alone only excludes a certificate for the entire angle enclosure. No conclusion about input robustness follows from exhausting a search budget.

### Eight-qubit comparison

The later matched search on set D is separate from the prespecified run. The two runs must not be pooled when reporting this comparison.

| Evaluation cap | Fidelity | Circuit | Gain in percentage points | Paired 95% interval |
|--:|--:|--:|--:|--:|
| 64 | 6 | **19** | 3.25 | [1.75, 5.00] |
| 256 | 23 | **32** | 2.25 | [1.00, 3.75] |
| 1,024 | 41 | **47** | 1.50 | [0.25, 3.00] |
| 4,096 | 56 | **63** | 1.75 | [0.50, 3.00] |

A case counts only if the original prediction was correct, the outcome is explicitly `certified` and the completion count is within the cap. A search that finds a counterexample in its first box contributes zero certificates. The [regression tests](../review/checks.py) cover that case.

### Paired intervals

For each image, sum the five paired differences of the binary certification indicators. Resample 40 images with replacement in each of the two classes, keeping the five checkpoints together. Divide each sum by 400 and multiply by 100. The 2.5th and 97.5th percentiles of 4,000 replicates give the interval in percentage points, conditional on the frozen checkpoints.

The four-qubit subdivision analysis initializes NumPy's default generator with seed 20261123 for each comparison. The eight-qubit analysis initializes it once with seed 20261120 and processes caps in ascending order. The [analysis script](../review/reproduce.py) preserves the original within-class ordering through local image groups.

### Scaling study

The scaling figure uses PCA encoders and matrix-free Circuit bounds. Its denominator is **400** through ten qubits and **240** at twelve qubits, where only three seeds were trained. At twelve qubits and radius 0.1, Circuit certifies 221 MNIST and 174 Fashion-MNIST cases. At radius 0.5 these counts drop to zero and three. These results use a different verifier configuration and cap from the four-qubit dense comparison.

## Scope and provenance

| Public record | Source and schema |
|:--|:--|
| [subdivision.csv](../review/subdivision.csv) | Four-qubit matched searches. Two rows per case. C denotes Circuit and F denotes Fidelity. The completion count is populated only for certified outcomes. |
| [input_outcomes.csv](../review/data/input_outcomes.csv) | One row per four-qubit case. Geometry and confirmed pixel-flip flags come from the learned-encoder search logs and PCA replay records. Join on encoder, task and local case. |
| [eight_qubit.csv](../review/data/eight_qubit.csv) | Paired outcomes from the five eight-qubit MNIST search logs. This study uses its own local case numbering. |
| [scaling.csv](../review/scaling.csv) | Aggregate numerators and denominators from the PCA width and radius table. This file supports replotting, without per-image inference. |

Within a task and encoder, `stratum` and `image_group` identify the 40 images in each class for resampling. These are local identifiers. The files contain no original dataset indices, raw images, account credentials or device job IDs.

The public example builds a new proof on a small model. The benchmark summaries are computed from recorded outcomes. Independently regenerating those outcomes would require the frozen models, original evaluation splits and experiment inputs. The original hardware counts and full proof traces are also outside this repository. The [separate distributional experiments](../COLAB_CELLS.md) can train fresh models.

The [paper snapshot](https://github.com/flavjoxhelollari/verihyq/tree/907fa078aef25e8b465cf46cdf873f22306e7404/review) preserves the earlier verifier and figures. Use the current checkout for the combined reproduction script.
