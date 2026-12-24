"""Support the original src.* imports in a source checkout and a wheel."""

from pathlib import Path

__version__ = "0.1.0"
__author__ = "Suryateja Metta"
_root = Path(__file__).resolve().parent.parent
if (_root / "models/sonifier.py").is_file() and (_root / "setup.py").is_file():
    __path__.append(str(_root))
