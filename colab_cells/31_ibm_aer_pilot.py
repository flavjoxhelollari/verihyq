"""Colab cell 31: run Qiskit Aer/Statevector pilot on an existing checkpoint."""
from __future__ import annotations

import os
import subprocess, sys
from pathlib import Path

_project_root = Path.cwd()
_env = dict(os.environ)
_env['PYTHONPATH'] = str(_project_root) + os.pathsep + _env.get('PYTHONPATH', '')
subprocess.run([sys.executable, 'experiments/run_qiskit_reliability.py', '--config', 'configs/ibm_pilot.yaml', '--mode', 'aer_ideal', '--max_anchors', '3', '--shots', '1024'], check=True, env=_env)
