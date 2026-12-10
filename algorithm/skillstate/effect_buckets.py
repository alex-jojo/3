"""Shared SkillState effect buckets entry point."""
from .python_replay.effect_buckets import (
    for_family, group, initial_outputs, json_key, main, observed_effect, with_inspection_evidence,
)


if __name__ == "__main__":
    main()
