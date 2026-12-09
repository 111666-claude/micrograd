# Ensures the repository root is importable when pytest is launched as a
# console script from the repository root (``pytest`` does not necessarily put
# the current working directory on ``sys.path`` the way ``python -m pytest``
# does).  Intentionally empty of test logic.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
