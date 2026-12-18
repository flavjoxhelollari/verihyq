"""Read the IBM Quantum token from the environment or a hidden prompt."""
import os
from getpass import getpass

if not os.environ.get("IBM_QUANTUM_TOKEN", "").strip():
    token = getpass("IBM Quantum token (hidden): ").strip()
    if not token:
        raise ValueError("No token supplied. Hardware access is optional.")
    os.environ["IBM_QUANTUM_TOKEN"] = token
    del token
print("IBM_QUANTUM_TOKEN is set for this runtime.")
