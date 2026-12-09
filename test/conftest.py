# Make the repository root importable regardless of the current working
# directory or how pytest is invoked (console script vs ``python -m pytest``,
# absolute test paths from another directory, etc.).
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
