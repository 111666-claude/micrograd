"""Pytest bootstrap for the micrograd workspace.

The README documents ``python -m pytest`` (which puts the working directory on
``sys.path``), but the ``pytest`` console script does not.  This root
``conftest.py`` makes the repository root importable in either invocation so
``import micrograd`` resolves to this checkout.
"""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
