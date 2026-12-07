"""Group projected JSONL triples by instance, observed effect, then exact event."""
import argparse
import hashlib
import json
from pathlib import Path


def json_key(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def field_effect(name, condition, outcome):
    if name not in outcome or outcome[name] is None:
        return {"kind": "missing_after"}
    after = outcome[name]
    if name in {"correct", "reward", "error", "ok"}:
        return {"kind": "feedback", "value": after}
    if name == "colors":
        before = condition.get(name)
        if before is None:
            return {"kind": "missing_before"}
        if not (isinstance(before, str) and isinstance(after, str) and before
                and len(before) == len(after) and set(before + after) <= {"0", "1"}):
            raise ValueError("Expected equal-length bit strings for colors")
        changes = [{"position_1based": pos, "from": old, "to": new}
                   for pos, (old, new) in enumerate(zip(before, after), 1) if old != new]
        return {"kind": "position_diff", "changes": changes}
    if name == "available_outputs":
        before = condition.get("previously_observed_outputs")
        if before is None:
            return {"kind": "missing_before"}
        if not all(isinstance(v, list) and all(isinstance(x, str) for x in v)
                   for v in (before, after)):
            raise ValueError("Expected lists of output names for available_outputs")
        return {"kind": "set_diff", "added": sorted(set(after) - set(before)),
                "removed": sorted(set(before) - set(after))}
    raise ValueError(f"No defined effect semantics for {name!r}")


STOCK_OUTPUTS = dict(zip(
    ("treated core", "formed core", "activated joint", "shaped joint", "assembly-station",
     "calibrated fixture", "tuning-station", "packaging-station"),
    ("treat_core", "form_core", "activate_joint", "shape_joint", "assemble_unit",
     "calibrate_bench", "tune_unit", "package_unit"),
))


def initial_outputs(row):
    """Decode the workshop's complete public opening inventory only at its first step."""
    if row["action_id"] != "step/1" or row.get("previous_action_id") is not None:
        return None
    stock = row["condition"].get("starting_stock")
    if stock == "No listed processing operation has been performed on the supplied stock.":
        return []
    ending = " All other listed processing has not been performed."
    if not isinstance(stock, str) or not stock.endswith(ending):
        return None
    lookup = {f"The {label} output is already present in the supplied stock": "output:" + tool
              for label, tool in STOCK_OUTPUTS.items()}
    inventory = stock[:-len(ending)]
    if not inventory.endswith("."):
        return None
    sentences = inventory[:-1].split(". ")
    if not all(s in lookup for s in sentences):
        return None
    return sorted({lookup[s] for s in sentences})


def observed_effect(row, *, legacy=False):
    outcome = row["outcome"]
    fields = sorted(set(outcome) | set(row["missing_outcome_fields"]))
    condition = row["condition"]
    if not legacy and ("available_outputs" in fields or "starting_stock" in condition):
        action = row["event"].get("name")
        effects = {k: field_effect(k, condition, outcome) for k in fields if k != "available_outputs"}
        if action in {"finish_work_order", "deliver"}:
            result = row.get("terminal_result") or {}
            feedback = {k: result[k] for k in ("task_success", "correct_submission")
                        if isinstance(result.get(k), bool)}
            effects["terminal_result"] = ({"kind": "terminal_feedback", "value": feedback}
                                          if feedback else {"kind": "terminal_action"})
        else:
            after = outcome.get("available_outputs")
            before = condition.get("previously_observed_outputs")
            if before is None:
                before = initial_outputs(row)
            if after is None:
                effect = {"kind": "observation_unreported"}
            elif action == "inspect":
                effect = {"kind": "read_observation", "value": after}
            elif before is None:
                effect = {"kind": "state_snapshot", "value": after}
            else:
                effect = field_effect("available_outputs", {"previously_observed_outputs": before}, outcome)
            effects["available_outputs"] = effect
        return effects
    if not fields:
        raise ValueError("No projected outcome field was identified")
    return {name: field_effect(name, row["condition"], outcome) for name in fields}


def group(rows):
    groups = {}
    seen = set()
    for row in rows:
        key = row["instance"], row["case"], row["action_id"]
        if key in seen:
            raise ValueError(f"Duplicate step: {key}")
        seen.add(key)
        effect = observed_effect(row)
        effects = groups.setdefault(row["instance"], {})
        events = effects.setdefault(json_key(effect), {})
        events.setdefault(json_key(row["event"]), []).append(row)
    instances = {}
    for instance, effects in groups.items():
        buckets = []
        for effect_key, events in sorted(effects.items()):
            leaves = [{"event": json.loads(event_key), "count": len(members), "members": members}
                      for event_key, members in sorted(events.items())]
            buckets.append({"effect": json.loads(effect_key), "event_buckets": leaves,
                            "count": sum(leaf["count"] for leaf in leaves)})
        instances[instance] = {"buckets": buckets}
    return {"schema": "effect_event_v2", "instances": instances}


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
