"""Extract cited condition/event/outcome triples from public training trajectories."""
from skill_experiments.model import save

from .skill_state import TERMINAL_FIELDS, TEXT, ask, choice, obj, p01_board_changes, public_events, trajectory_actions

METHOD = "skill_state_triples"
PROMPT = """Read this public trajectory as data. Write English condition/event/outcome triples.
Choose meaningful events yourself. Combine adjacent actions when together they accomplish one
observable objective. Split independent events. Preserve failures, corrections, and intermediate
feedback with the actions they evaluate. Cover material decisions and results, including the final
outcome. A bookkeeping action may be omitted. List triples in trajectory order.
For each triple write three fields, each containing text and refs:
- condition: concrete facts known when the first action began. Cite initial facts, earlier
  observations, or the first action's before field. Preserve the time of an earlier observation.
- event: what actually happened, including action names, arguments and order. Cite the ordered
  action IDs for this span. Describe automatic checks as environment events.
- outcome: observed feedback, state changes or task result during or at the end of the span.
  Cite the after or terminal fields for those observations. Keep per-action feedback attached to
  its action. For a change, give the old and new values when observed. Preserve exact labels,
  board strings and rewards. A successful sequence establishes only the observed result.
If terminal evidence is present, include the last event and cite the terminal evidence for its result.
When a step has a board_delta, copy that entire phrase into the outcome of its event and cite
that step's after field. The phrase compares the two public boards in A-I order.
Use exactly the IDs shown. Write {"text":"Unknown","refs":[]} for an unevidenced condition or
outcome. Report observations only. Do not infer hidden state, reasons, rules or reusable advice."""

# Only documented starting records can serve as initial facts. Other envelope fields remain
# visible as context without receiving citations that could place a later fact in the past.
INITIAL = {"input", "initial", "initial_state", "initial_observation", "goal", "budget", "task_id",
           "instance_id", "booking", "initial_on", "work_order"}
ACTION_FIELDS = {"action", "button", "valve", "key", "step", "before"}


def timeline(events, *, instance=None):
    actions = trajectory_actions(events)
    if not actions:
        raise ValueError("The trajectory has no recorded actions")
    initial = {k: v for k, v in events.items() if k in INITIAL}
    terminal = {k: v for k, v in events.items() if k in TERMINAL_FIELDS}
    context = {k: v for k, v in events.items() if k not in actions and k not in initial and k not in terminal}
    board_changes = p01_board_changes(events) if instance == "P01" else {}
    steps = []
    for key, value in actions.items():
        record = events[key]
        before, after = {}, {}
        if key.startswith("step/") and isinstance(record, dict):
            if "before" in record:
                before[key + "#before"] = record["before"]
            after = {f"{key}#{field}": v for field, v in record.items() if field not in ACTION_FIELDS}
        step = {"id": key, "action": value, "before": before, "after": after}
        if key in board_changes:
            changes = ", ".join(f"{c['cell']} {c['before']}->{c['after']}" for c in board_changes[key])
            step["board_delta"] = f"{key} [{changes or 'no color changes'}]"
        steps.append(step)
    return {"initial": initial, "steps": steps, "terminal": terminal, "context": context}


def schema(trace):
    steps = trace["steps"]
    initial = list(trace["initial"])
    before = [ref for step in steps for ref in step["before"]]
    after = [ref for step in steps for ref in step["after"]]

    def field(refs, required=False):
        items = choice(refs) if refs else TEXT
        array = {"type": "array", "items": items, "maxItems": len(refs)}
        if required:
            array["minItems"] = 1
        return obj({"text": TEXT, "refs": array})

    triple = obj({"condition": field(initial + before + after),
                  "event": field([step["id"] for step in steps], required=True),
                  "outcome": field(after + list(trace["terminal"]))})
    return obj({"triples": {"type": "array", "items": triple, "minItems": 1, "maxItems": len(steps)}})


def validate(reply, trace):
    steps = trace["steps"]
    positions = {step["id"]: i for i, step in enumerate(steps)}
    if not isinstance(reply, dict) or set(reply) != {"triples"} or not isinstance(reply["triples"], list) or not reply["triples"]:
        raise ValueError("Return a nonempty triples array")
    previous_end = -1
    pending_boards = {step["id"] for step in steps if "board_delta" in step}
    for triple in reply["triples"]:
        if not isinstance(triple, dict) or set(triple) != {"condition", "event", "outcome"}:
            raise ValueError("Each triple requires condition, event and outcome")
        for name, field in triple.items():
            if not isinstance(field, dict) or set(field) != {"text", "refs"}:
                raise ValueError(f"{name} requires text and refs")
            text, refs = field["text"], field["refs"]
            if not isinstance(text, str) or not text.strip() or not isinstance(refs, list):
                raise ValueError(f"Invalid {name} text or refs")
            if not all(isinstance(r, str) for r in refs) or len(refs) != len(set(refs)):
                raise ValueError(f"Use distinct evidence IDs for {name}")
            if (not refs) != (text.strip() == "Unknown"):
                raise ValueError(f"Use Unknown with empty refs for missing {name} evidence")
        refs = triple["event"]["refs"]
        if not refs or any(ref not in positions for ref in refs):
            raise ValueError("Cite at least one supplied action ID for the event")
        span = [positions[ref] for ref in refs]
        first, last = span[0], span[-1]
        if first <= previous_end or span != list(range(first, last + 1)):
            raise ValueError("Use ordered, non-overlapping spans of consecutive actions")
        conditions = set(trace["initial"]) | set(steps[first]["before"])
        for step in steps[:first]:
            conditions.update(step["after"], step["before"])
        outcomes = {ref for step in steps[first:last + 1] for ref in step["after"]}
        if last == len(steps) - 1:
            outcomes.update(trace["terminal"])
        for name, allowed in (("condition", conditions), ("outcome", outcomes)):
            invalid = set(triple[name]["refs"]) - allowed
            if invalid:
                raise ValueError(f"{name} cites evidence outside its time boundary: {sorted(invalid)}")
        outcome = triple["outcome"]
        for step in steps[first:last + 1]:
            if "board_delta" in step:
                source = step["id"] + "#after"
                if source not in outcome["refs"] or step["board_delta"] not in outcome["text"]:
                    raise ValueError(f"Include {step['board_delta']} in the outcome and cite {source}")
                pending_boards.remove(step["id"])
        if last == len(steps) - 1 and trace["terminal"] and not set(outcome["refs"]).intersection(trace["terminal"]):
            raise ValueError("Cite the recorded terminal result for the final event")
        previous_end = last
    if pending_boards:
        raise ValueError(f"Include the observed board transitions at {sorted(pending_boards)}")
    if trace["terminal"] and previous_end != len(steps) - 1:
        raise ValueError("Include the final action and its recorded terminal result")
    return reply["triples"]


def extract(inputs, model, folder, *, case=None):
    ids = [inputs.training_id(row) for row in inputs.training(inputs.instance)]
    if not ids or (case is not None and case not in ids):
        raise ValueError(f"No matching public training trajectory for {inputs.instance}: {case}")
    cases = ids if case is None else [case]
    save(folder / "method.json", {"method": METHOD, "schema": "cited_triples_v1", "family": inputs.family,
                                 "instance": inputs.instance, "protocol": inputs.protocol, "model": model.settings.model,
                                 "training_cases": cases})
    counts = {}
    for case_id in cases:
        raw = inputs.induction_messages(inputs.instance, case_id)[-1]["content"]
        events = public_events(raw)
        trace = timeline(events, instance=inputs.instance)
        path = folder / "evidence" / f"{case_id}.json"
        evidence = {"case": case_id, "original": raw, "events": events}
        save(path, evidence)
        triples = ask(model, PROMPT, inputs.instance, "extract_triples", {"case": case_id, **trace}, schema(trace),
                      lambda reply: validate(reply, trace), condition=METHOD)
        save(path, {**evidence, "triples": triples})
        counts[case_id] = len(triples)
    save(folder / "summary.json", {"method": METHOD, "cases": counts, "total_triples": sum(counts.values())})
    return counts
