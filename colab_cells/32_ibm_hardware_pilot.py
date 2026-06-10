"""Colab cell 32: submit a small IBM hardware reliability pilot. Requires IBM token and Qiskit Runtime access."""
from __future__ import annotations

import os
import subprocess, sys
from pathlib import Path

_project_root = Path.cwd()
_env = dict(os.environ)
_env['PYTHONPATH'] = str(_project_root) + os.pathsep + _env.get('PYTHONPATH', '')
subprocess.run([sys.executable, 'experiments/run_qiskit_reliability.py', '--config', 'configs/ibm_pilot.yaml', '--mode', 'hardware', '--max_anchors', '2', '--shots', '1024'], check=True, env=_env)
