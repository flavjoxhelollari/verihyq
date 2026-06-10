"""Colab cell 08: optional Qiskit Aer/Statevector smoke test. Run after installing Qiskit."""
from __future__ import annotations

import os
import subprocess, sys
from pathlib import Path

_project_root = Path.cwd()
_env = dict(os.environ)
_env['PYTHONPATH'] = str(_project_root) + os.pathsep + _env.get('PYTHONPATH', '')
subprocess.run([sys.executable, 'experiments/run_qiskit_reliability.py', '--config', 'configs/smoke.yaml', '--mode', 'aer_ideal', '--max_anchors', '1', '--shots', '128'], check=True, env=_env)
