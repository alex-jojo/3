"""Compatibility entry point for :mod:`algorithm.skillstate.prepare_suite`."""

from .skillstate.prepare_suite import *  # noqa: F403
from .skillstate.prepare_suite import main


if __name__ == "__main__":
    raise SystemExit(main())
