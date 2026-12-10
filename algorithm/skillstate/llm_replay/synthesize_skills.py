"""Synthesize SkillState policies with direct LLM replay on public training actions."""
import argparse
import json
import sys
from pathlib import Path

from ..python_replay.bucket_skills import dump, generate_instance
from ..python_replay.synthesize_skills import MODEL, model_factory
from ..python_replay.task_effects import PUBLIC_SCHEMAS


def load_l1(inputs, instance, args, factory, scope):
    l1_root = args.l1_root or args.output / "L1" / scope
    if args.l1_root is None:
        for retry in range(3):
            try:
                generate_instance(inputs, instance, args.buckets, l1_root, args.workers, factory, args.gpu, MODEL)
                break
            except RuntimeError as exc:
                if retry == 2 or not str(exc).startswith("Some buckets are incomplete"):
                    raise
                print(instance, "retrying incomplete L1 buckets", flush=True)
    return json.loads((l1_root / instance / "skills.json").read_bytes())


def run_instance(inputs, instance, args, factory):
    from .l2_refinement import refine
    from ..python_replay.effect_buckets import for_family
    data = for_family(json.loads(args.buckets.read_bytes()), inputs.family)
    scope = inputs.family if data.get("schema") in PUBLIC_SCHEMAS else ""
    rows = load_l1(inputs, instance, args, factory, scope)
    folder = args.output / "L2" / scope / instance
    refine(inputs, instance, rows, data, folder,
           factory, args.workers, args.max_reflections)


def main(*, runner=run_instance, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("instances", nargs="+")
    parser.add_argument("--family", help="Disambiguate benchmark instance IDs")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port", type=int, required=True, help="Local vLLM port for the supplied GPU")
    parser.add_argument("--buckets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--l1-root", type=Path, help="Reuse completed L1 outputs from this directory")
    parser.add_argument("--max-reflections", type=int, choices=range(4), default=3)
    args = parser.parse_args()
    from skill_experiments.family_inputs import FamilyInputs
    from ..python_replay.python_triples import resolve
    families = json.loads(args.buckets.read_bytes()).get("families", {})
    for iid in args.instances:
        if args.family and iid in families and families[iid] != args.family:
            parser.error(f"{iid} belongs to {families[iid]} in the supplied buckets")
    from .replay_pool import replay_factory
    factory = replay_factory(args.gpu, args.port, model_factory, MODEL)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for instance in args.instances:
        family = None
        try:
            family, _ = resolve(instance, args.family or families.get(instance))
            inputs = FamilyInputs(family, instance)
            runner(inputs, instance, args, factory)
            results[instance] = {"status": "completed"}
        except Exception as exc:
            print(instance, repr(exc), flush=True)
            results[instance] = {"status": "failed", "error": repr(exc)}
        status_root = args.output / family if families and family else args.output
        status_root.mkdir(parents=True, exist_ok=True)
        dump(status_root / f"gpu{args.gpu}-status.json", results)
    return int(any(row["status"] == "failed" for row in results.values()))


if __name__ == "__main__":
    sys.exit(main())
