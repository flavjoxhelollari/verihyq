"""Colab cell 07: make smoke figures and LaTeX tables."""
from __future__ import annotations

import os
import subprocess, sys
from pathlib import Path

_project_root = Path.cwd()
_env = dict(os.environ)
_env['PYTHONPATH'] = str(_project_root) + os.pathsep + _env.get('PYTHONPATH', '')
subprocess.run([sys.executable, 'plotting/make_all_figures.py', '--config', 'configs/smoke.yaml'], check=True, env=_env)
