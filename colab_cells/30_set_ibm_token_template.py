"""Colab cell 30: set IBM token. Replace the placeholder before running hardware jobs."""
from __future__ import annotations

import os
# Paste your token below, or set it in Colab secrets and assign it here.
os.environ['IBM_QUANTUM_TOKEN'] = 'PASTE_YOUR_IBM_QUANTUM_TOKEN_HERE'
assert os.environ['IBM_QUANTUM_TOKEN'] != 'PASTE_YOUR_IBM_QUANTUM_TOKEN_HERE', 'Replace the placeholder token first.'
print('IBM_QUANTUM_TOKEN is set for this runtime.')
