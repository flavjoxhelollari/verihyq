"""Colab cell 02: optional Qiskit dependencies for Aer and IBM hardware deployment."""
from __future__ import annotations

import os
import subprocess, sys
from pathlib import Path

_project_root = Path.cwd()
_env = dict(os.environ)
_env['PYTHONPATH'] = str(_project_root) + os.pathsep + _env.get('PYTHONPATH', '')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', '-r', 'requirements_qiskit.txt'], check=True, env=_env)
print('Qiskit dependencies installed. Runtime restart may be needed if Colab had older Qiskit packages loaded.')
