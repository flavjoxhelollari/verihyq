from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Make the project package importable when this file is executed by path,
# e.g. `python experiments/train_models.py` from Colab. Without this,
# Python puts `experiments/` on sys.path instead of the project root.
import sys
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end smoke test for the VeriHyQ Colab suite.")
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--with_qiskit", action="store_true")
    args = parser.parse_args()
    py = sys.executable
    run([py, "experiments/train_models.py", "--config", args.config, "--quick", "--overwrite"])
    run([py, "experiments/run_verification.py", "--config", args.config, "--quick"])
    run([py, "experiments/run_stability_reliability_crossing.py", "--config", args.config, "--quick"])
    run([py, "experiments/run_reliability_sweep.py", "--config", args.config, "--quick", "--overwrite"])
    run([py, "plotting/make_all_figures.py", "--config", args.config])
    if args.with_qiskit:
        run([py, "experiments/run_qiskit_reliability.py", "--config", args.config, "--mode", "aer_ideal", "--max_anchors", "1", "--shots", "128"])
    print("\nSmoke suite completed. Check outputs_smoke/csv/", flush=True)


if __name__ == "__main__":
    main()
