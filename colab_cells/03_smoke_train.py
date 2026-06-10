"""Colab cell 03: train tiny synthetic binary and multiclass smoke checkpoints."""
from __future__ import annotations

import os
import subprocess, sys
from pathlib import Path

_project_root = Path.cwd()
_env = dict(os.environ)
_env['PYTHONPATH'] = str(_project_root) + os.pathsep + _env.get('PYTHONPATH', '')
subprocess.run([sys.executable, 'experiments/train_models.py', '--config', 'configs/smoke.yaml', '--quick', '--overwrite'], check=True, env=_env)
