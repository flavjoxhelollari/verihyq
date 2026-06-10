"""Colab cell 22: run main stability/reliability crossing experiment."""
from __future__ import annotations

import os
import subprocess, sys
from pathlib import Path

_project_root = Path.cwd()
_env = dict(os.environ)
_env['PYTHONPATH'] = str(_project_root) + os.pathsep + _env.get('PYTHONPATH', '')
subprocess.run([sys.executable, 'experiments/run_stability_reliability_crossing.py', '--config', 'configs/colab_pro.yaml'], check=True, env=_env)
