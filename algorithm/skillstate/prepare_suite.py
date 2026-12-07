"""Prepare and audit the 48-instance L1 inputs from public training trajectories."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .bucket_skills import build_tasks, dump
from .effect_buckets import group
from .python_triples import PROJECTIONS, run


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for prefix in ("MX", "P", "GB", "W"):
        instances = [iid for iid in PROJECTIONS if iid[:-2] == prefix]
        triples_path = output / f"{prefix}-triples.jsonl"
        counts = run(instances, triples_path)
        source = triples_path.read_bytes()
        rows = [json.loads(line) for line in source.splitlines()]
        data = group(rows)
        data["source_sha256"] = hashlib.sha256(source).hexdigest()
        for iid in instances:
            tasks = build_tasks(data, iid)
            members = [member for task in tasks for member in task["evidence"]]
            cases = {member["case"] for member in members}
            if len(cases) != 20 or len(members) != counts[iid]:
                raise ValueError(f"Incomplete training coverage for {iid}")
            if any(not member["condition"] for member in members):
                raise ValueError(f"Missing pre-action condition in {iid}")
            missing = Counter(field for member in members for field in member["missing_outcome_fields"])
            manifest[iid] = {"cases": len(cases), "actions": len(members), "buckets": len(tasks),
                             "missing_outcome_fields": dict(missing)}
        dump(output / f"{prefix}-buckets.json", data)
    dump(output / "input-summary.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)


if __name__ == "__main__":
    main()
