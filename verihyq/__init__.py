"""VeriHyQ distributional verification and checkpoint audits."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("verihyq-checker")
except PackageNotFoundError:
    __version__ = "2.2.0"
