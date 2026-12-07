"""Prepare all public training inputs and report action and channel coverage."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .bucket_skills import build_tasks, dump
from .effect_buckets import group, observed_effect
from .python_triples import catalog, run


def audit(rows, data, instance, count):
    tasks = build_tasks(data, instance)
    members = [m for task in tasks for m in task["evidence"]]
    expected = {(r["case"], r["action_id"]) for r in rows}
    actual = {(r["case"], r["action_id"]) for r in members}
    if len({r["case"] for r in rows}) != 20 or len(actual) != count or actual != expected:
        raise ValueError(f"Incomplete training coverage for {instance}")
    channels = Counter(dict.fromkeys(("state", "observations", "feedback", "any"), 0))
    missing, unmapped = Counter(), Counter()
    for row in rows:
        effect = observed_effect(row)
        comparable = effect.get("state", {}).get("compared", False)
        channels["state"] += comparable
        channels["observations"] += bool(row["observations"])
        channels["feedback"] += bool(row["feedback"])
        channels["any"] += bool(comparable or row["observations"] or row["feedback"])
        missing.update(e["op"] for e in row["state_diff"] if e["op"].startswith("missing_"))
        unmapped.update(row["unmapped_paths"])
    return {"cases": 20, "actions": count, "buckets": len(tasks), "verifiable_actions": dict(channels),
            "missing_state_fields": dict(missing), "unmapped_paths": dict(unmapped)}


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for family, iid in sorted(catalog()):
        groups[family, iid[:-2]].append((family, iid))
    manifest = {}
    for (family, prefix), entries in groups.items():
        root = output / family
        triples = root / f"{prefix}-triples.jsonl"
        counts = run(entries, triples)
        source = triples.read_bytes()
        rows = [json.loads(line) for line in source.splitlines()]
        data = group(rows)
        data["source_sha256"] = hashlib.sha256(source).hexdigest()
        for _, iid in entries:
            key = f"{family}/{iid}"
            manifest[key] = audit([r for r in rows if r["instance"] == iid], data, iid, counts[key])
        dump(root / f"{prefix}-buckets.json", data)
        dump(output / "input-summary.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)


if __name__ == "__main__":
    main()
