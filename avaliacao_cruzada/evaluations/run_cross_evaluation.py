#!/usr/bin/env python3
"""Prepare, run, or resume the common-question cross-evaluation (never trains models)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rlllmf.cross_experiment import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
