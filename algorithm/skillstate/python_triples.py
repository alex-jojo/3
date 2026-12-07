"""Project public benchmark training trajectories into structured condition, event and outcome fields."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..skill_state import public_events

# Each column is a list of output fields and source addresses in priority order.
# "previous" always refers to the immediately preceding action's receipt.
PREFIX_PROJECTIONS = {
    "MX": ("boolean", {
        "condition": {"email": ["opening.input.email"]},
        "event": {"submitted": ["action"]},
        "outcome": {"correct": ["terminal.correct"]},
    }),
    "GB": ("multi_select", {
        "condition": {"order": ["opening.initial.order"],
                      "box": ["before.box", "previous.observation.box", "first.initial.box"]},
        "event": {"tool": ["action.tool"], "item": ["action.arguments.item"]},
        "outcome": {"reward": ["after.observation.reward"]},
    }),
    "P": ("state_prediction", {
        "condition": {"colors": ["before.colors", "previous.after.colors", "first.initial_observation.colors"]},
        "event": {"name": ["action.name"], "button": ["action.button"]},
        "outcome": {"colors": ["after.after.colors", "terminal.terminal_observation.colors"]},
    }),
    "W": ("dependency", {
        "condition": {"work_order_id": ["opening.initial.work_order_id"],
                      "required_output": ["opening.initial.required_output"],
                      "starting_stock": ["opening.initial.starting_stock"],
                      "previously_observed_outputs": ["previous.observation.observation.available_outputs"]},
        "event": {"name": ["action.name"]},
        "outcome": {"available_outputs": ["after.observation.observation.available_outputs"]},
    }),
}


PROJECTIONS = {
    f"{prefix}{number:02d}": projection
    for prefix, projection in PREFIX_PROJECTIONS.items()
    for number in range(1, 13)
}


# These keys describe the public trajectory envelope. Nested state and action
# values are passed through unchanged, including strings and structured objects.
INITIAL = {"input", "initial", "goal", "budget", "task_id", "instance_id"}
TERMINAL = {"outcome", "terminal", "end_reason", "task_success", "reward", "feedback"}
STEP_FEEDBACK = {"after", "observation", "reward", "feedback", "outcome"}


def projection_timeline(events):
    """Index the public records used by the deterministic projection."""
    initial = {k: v for k, v in events.items() if k in INITIAL or k.startswith("initial_")}
    terminal = {k: v for k, v in events.items() if k in TERMINAL or k.startswith(("terminal_", "final_"))}
    context = {}
    steps = []
    for key, record in events.items():
        if key in initial or key in terminal or key == "end_action":
            continue
        if key != "submitted" and not key.startswith("step/"):
            context[key] = record
            continue
        action = record
        before, after = {}, {}
        if key.startswith("step/") and isinstance(record, dict):
            if "before" in record:
                before[key + "#before"] = record["before"]
            fields = {k: v for k, v in record.items() if k not in {"step", "before"}}
            if "action" in fields:
                action = fields.pop("action")
                feedback = fields
            else:
                action = {k: v for k, v in fields.items() if k not in STEP_FEEDBACK}
                feedback = {k: v for k, v in fields.items() if k in STEP_FEEDBACK}
                if not action:
                    raise ValueError(f"Missing public action at {key}")
            after = {f"{key}#{field}": value for field, value in feedback.items()}
        steps.append({"id": key, "action": action, "before": before, "after": after})
    if "end_action" in events:
        end_action = events["end_action"]
        name = end_action.get("name") if isinstance(end_action, dict) else end_action
        if isinstance(name, str) and name.startswith("automatic_"):
            terminal["end_action"] = end_action
        else:
            steps.append({"id": "end_action", "action": end_action, "before": {}, "after": {}})
    if not steps:
        raise ValueError("The trajectory has no recorded actions")
    trace = {"initial": initial, "steps": steps, "context": context}
    if terminal:
        trace["terminal_result"] = (next(iter(terminal.values()))
                                    if len(terminal) == 1 and "end_action" not in terminal else terminal)
    return trace


def project(fields, sources):
    values, refs = {}, {}
    for name, addresses in fields.items():
        for address in addresses:
            value = sources
            for part in address.split("."):
                if not isinstance(value, dict) or part not in value:
                    break
                value = value[part]
            else:
                values[name] = value
                refs[name] = address
                break
    return values, refs


def extract_case(instance, case, trace):
    _, columns = PROJECTIONS[instance]
    previous, previous_id = {}, None
    for index, step in enumerate(trace["steps"]):
        action_id = step["id"]
        after = {ref.removeprefix(action_id + "#"): value for ref, value in step["after"].items()}
        final = index == len(trace["steps"]) - 1
        sources = {"opening": trace["initial"], "first": trace["initial"] if index == 0 else {},
                   "previous": previous, "before": step["before"].get(action_id + "#before", {}),
                   "action": step["action"], "after": after,
                   "terminal": trace.get("terminal_result") if final else None}
        row = {"instance": instance, "case": case, "action_id": action_id,
               "recorded_action": step["action"], "previous_action_id": previous_id, "refs": {}}
        for column, fields in columns.items():
            row[column], row["refs"][column] = project(fields, sources)
        if not row["event"]:
            raise ValueError(f"{instance}/{case}/{action_id}: cannot identify recorded action")
        row["missing_outcome_fields"] = sorted(columns["outcome"].keys() - row["outcome"].keys())
        if final and "terminal_result" in trace:
            row["terminal_result"] = trace["terminal_result"]
        yield row
        previous, previous_id = after, action_id


def run(instances, out):
    from skill_experiments.family_inputs import FamilyInputs
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    counts = {}
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=out.parent, delete=False) as stream:
            temporary = Path(stream.name)
            for instance in instances:
                family, _ = PROJECTIONS[instance]
                inputs = FamilyInputs(family, instance)
                counts[instance] = 0
                for training_row in inputs.training(instance):
                    case = inputs.training_id(training_row)
                    raw = inputs.induction_messages(instance, case)[-1]["content"]
                    for row in extract_case(instance, case, projection_timeline(public_events(raw))):
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        counts[instance] += 1
        temporary.replace(out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", choices=PROJECTIONS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run([args.instance] if args.instance else PROJECTIONS, args.out)))


if __name__ == "__main__":
    main()
