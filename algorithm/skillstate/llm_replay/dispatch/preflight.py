"""Prepare the v8 plan in the staged Event L2 run directory."""
from pathlib import Path

from algorithm.skillstate.llm_replay.prepare_event_suite import write_plan


if __name__ == '__main__':
    write_plan(Path(__file__).resolve().parent)
