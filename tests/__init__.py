"""Test package for ``llm_stop_conditions``.

The project uses a ``src/`` layout, so the package is not importable from a
bare checkout unless it has been installed (``pip install -e .``) or ``src``
is on ``sys.path``.  To keep the standard-library test runner working without
any installation step::

    python -m unittest discover -s tests

we prepend the ``src`` directory to ``sys.path`` here.  ``unittest`` imports
this package before discovering test modules, so the path is set up in time.
This is a no-op when the package is already importable (e.g. installed in the
environment or run under ``pytest`` with the project on the path).
"""

from __future__ import annotations

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)
