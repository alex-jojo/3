"""Group projected JSONL triples by instance, observed effect, then exact event."""
import argparse
import hashlib
import json
from pathlib import Path

from .legacy_effects import observed_effect as legacy_effect
from .public_steps import initial_outputs
from .state_diff import evidence_effect
from .task_effects import PUBLIC_SCHEMAS, SEMANTIC_SCHEMA, bucket_signature


def json_key(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def observed_effect(row, *, legacy=False):
    if row.get("schema") == "public_action_v3":
        return evidence_effect(row)
    return legacy_effect(row, legacy=legacy)


def with_inspection_evidence(rows):
    """Recover prior public citation bindings when regrouping older action exports."""
    receipts, reports = {}, []
    for row in rows:
        if row.get("family") == "multi_select" and row["instance"].startswith("PR") and row.get("schema") == "public_action_v3":
            tool = row["event"].get("tool")
            episode = row["instance"], row["case"]
            if tool == "inspect":
                obs = row["observations"]
                if "observation.evidence_id" in obs and "observation.check_id" in obs:
                    step = int(row["action_id"].removeprefix("step/"))
                    refs = row["refs"]["outcome"]
                    binding = {k: refs["observations/observation." + k] for k in ("check_id", "evidence_id")}
                    receipts.setdefault(episode, []).append((step, obs["observation.evidence_id"],
                                                             obs["observation.check_id"], binding))
            elif tool == "submit_report" and "inspection_evidence" not in row["condition"]:
                reports.append((episode, row))
                continue
        yield row
    for episode, row in reports:
        step = int(row["action_id"].removeprefix("step/"))
        prior = [item for item in sorted(receipts.get(episode, []), key=lambda r: r[0]) if item[0] < step]
        if prior:
            condition = {**row["condition"], "inspection_evidence": {r[1]: r[2] for r in prior}}
            refs = row["refs"]
            before = {**refs["before"], "inspection_evidence": {r[1]: r[3] for r in prior}}
            row = {**row, "condition": condition, "refs": {**refs, "before": before}}
        yield row


def group(rows):
    groups = {}
    seen = set()
    version = None
    families = {}
    scopes = {}
    for row in with_inspection_evidence(rows):
        current = SEMANTIC_SCHEMA if row.get("schema") == "public_action_v3" else "effect_event_v2"
        if version and current != version:
            raise ValueError("Mixed projection schemas")
        version = current
        family = row.get("family")
        iid = row["instance"]
        scopes.setdefault(iid, set()).add(family)
        key = family, iid, row["case"], row["action_id"]
        if key in seen:
            raise ValueError(f"Duplicate step: {key}")
        seen.add(key)
        event, effect = bucket_signature(row) if current == SEMANTIC_SCHEMA else (row["event"], observed_effect(row))
        effects = groups.setdefault((family, iid), {})
        events = effects.setdefault(json_key(effect), {})
        events.setdefault(json_key(event), []).append(row)
    instances = {}
    for (family, iid), effects in groups.items():
        instance = iid if len(scopes[iid]) == 1 else f"{family}/{iid}"
        families[instance] = family
        buckets = []
        for effect_key, events in sorted(effects.items()):
            leaves = [{"event": json.loads(event_key), "count": len(members), "members": members}
                      for event_key, members in sorted(events.items())]
            buckets.append({"effect": json.loads(effect_key), "event_buckets": leaves,
                            "count": sum(leaf["count"] for leaf in leaves)})
        instances[instance] = {"buckets": buckets}
    result = {"schema": version or "effect_event_v2", "instances": instances}
    if version in PUBLIC_SCHEMAS:
        result["families"] = families
    return result


def for_family(data, family):
    """Select unambiguous instance-local keys for training in one benchmark family."""
    if data.get("schema") not in PUBLIC_SCHEMAS:
        return data
    keys = [k for k, v in data["families"].items() if v == family]
    return {**data, "instances": {k.split("/")[-1]: data["instances"][k] for k in keys},
            "families": {k.split("/")[-1]: family for k in keys}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("triples", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.triples.read_bytes()
    result = group(json.loads(line) for line in data.splitlines() if line.strip())
    result["source_sha256"] = hashlib.sha256(data).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
