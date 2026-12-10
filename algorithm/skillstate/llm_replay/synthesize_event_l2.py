"""Induce one conditional rule per concrete action from public training triples."""
import sys

from ..event_library import CountedFactory, read, run_library, usage
from .event_family import partition_actions
from .group_refinement import VERSION
from .l2_refinement import refine_group
from .synthesize_skills import main


def run_instance(inputs, instance, args, factory):
    return run_library(inputs, instance, args, factory, VERSION, refine_group,
                       partitioner=partition_actions, parallel_actions=True)


if __name__ == '__main__':
    sys.exit(main(runner=run_instance, description=__doc__))
