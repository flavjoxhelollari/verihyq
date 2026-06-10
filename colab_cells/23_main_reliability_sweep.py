"""Colab cell 23: run main simulated reliability sweep."""
from __future__ import annotations

import os
import subprocess, sys
from pathlib import Path

_project_root = Path.cwd()
_env = dict(os.environ)
_env['PYTHONPATH'] = str(_project_root) + os.pathsep + _env.get('PYTHONPATH', '')
subprocess.run([sys.executable, 'experiments/run_reliability_sweep.py', '--config', 'configs/colab_pro.yaml', '--resume'], check=True, env=_env)
