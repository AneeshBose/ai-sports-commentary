#!/usr/bin/env python3
"""Entry point: ``python main.py --help`` (implementation lives in ``commentator/cli.py``)."""

import sys

from commentator.cli import main

if __name__ == "__main__":
    sys.exit(main())
