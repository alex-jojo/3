"""Compatibility entry point for :mod:`algorithm.skillstate.synthesize_skills`."""

from .skillstate.synthesize_skills import *  # noqa: F403
from .skillstate.synthesize_skills import main


if __name__ == "__main__":
    raise SystemExit(main())
