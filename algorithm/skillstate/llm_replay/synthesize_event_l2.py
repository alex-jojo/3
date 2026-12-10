"""Induce a library of LLM-authored event-family policies from public training actions."""
import sys

from ..event_library import CountedFactory, read, run_library, usage
from .group_refinement import VERSION
from .l2_refinement import refine_group
from .synthesize_skills import main


def run_instance(inputs, instance, args, factory):
    return run_library(inputs, instance, args, factory, VERSION, refine_group)


if __name__ == '__main__':
    sys.exit(main(runner=run_instance, description=__doc__))
