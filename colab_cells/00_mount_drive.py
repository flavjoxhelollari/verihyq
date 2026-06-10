"""Colab cell 00: mount Google Drive and enter the project folder."""
from __future__ import annotations

import os
from pathlib import Path

try:
    from google.colab import drive  # type: ignore
    drive.mount('/content/drive')
    ROOT = Path('/content/drive/MyDrive/verihyq_colab_suite')
except Exception:
    ROOT = Path.cwd()

if ROOT.exists():
    os.chdir(ROOT)
print(f"Working directory: {Path.cwd()}")
