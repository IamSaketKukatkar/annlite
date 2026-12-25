"""Lets ``python -m annlite`` behave like the ``annlite`` command."""

import sys

from annlite.cli import main

if __name__ == "__main__":
    sys.exit(main())
