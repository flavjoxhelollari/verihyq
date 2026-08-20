# Source provenance for the public checker package

This package was assembled from the VeriHyQ code already used in the paper/experiment workflow, then the public UI and validation layer were tightened for deployment.

Core modules verified against the current Colab experiment suite on 2026-08-20:

| Module | SHA-256 |
|---|---|
| `verihyq/models.py` | `8cf272e81d38a8737c82bc0499ee75d7c0af34f56ae3e1742d43badbb0fd4a86` |
| `verihyq/bounds.py` | `969f164f62a35415406755b8ec8ae62a6c766f60f2c84ceceaa3b534256df5ce` |
| `verihyq/manifest.py` | `327b7bc663d2345192e6f222fc453e0b4468843d5e65e7e0bd296d9621a0194e` |
| `verihyq/local_lipschitz.py` | `7b7fdb9cd30850b056e4bfec3ff65419cc760dfe84fa9943cba9f900fcfbd025` |
| `verihyq/bounds_v3.py` | `9ecc96fa785270fe3a9fd903f06f75dd0c4a0008fe673627951b0d331d77861d` |
| `verihyq/local_lipschitz_fast.py` | `04aa5b99d32cc37c580915abb19241966265f33be5d2734a0594f7cc53ed83c7` |

Checker-facing modules (`checker.py`, `kernel_check.py`, `report.py`, `cli.py`, `certificates.py`, and the tier-correct `reliability.py`) come from the updated pre-deployment checker suite and were integrated with the current core modules.

Deployment-specific changes in this package:

- strict `ToleranceSpec` validation;
- local certificates now fail closed when anchors are missing instead of silently falling back to a global certificate;
- any rejected stored derivation makes the combined audit status unusable/FAIL;
- public upload size limit and safe tensor-only loading are surfaced explicitly;
- server filesystem paths are hidden in hosted mode;
- a deterministic synthetic demo was added;
- the UI no longer describes the Python arithmetic re-checker as a completed independent proof kernel;
- robustness, stability, and reliability remain visibly separate instead of being collapsed into one primary verdict;
- local IBP wording was changed from “usually fixes vacuity” to the paper-consistent claim that it *can* tighten at smaller radii and is scope-limited;
- regression tests and GitHub Actions CI were added.
