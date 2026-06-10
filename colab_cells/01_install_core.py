"""Colab cell 01: install core dependencies only. Use before smoke tests."""
from __future__ import annotations

import os
import subprocess, sys
from pathlib import Path

_project_root = Path.cwd()
_env = dict(os.environ)
_env['PYTHONPATH'] = str(_project_root) + os.pathsep + _env.get('PYTHONPATH', '')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements_core.txt'], check=True, env=_env)
print('Core dependencies installed.')
