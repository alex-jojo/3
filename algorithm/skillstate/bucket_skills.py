"""Generate one English Markdown skill per leaf of an existing outcome/event bucket file."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

from .task_effects import DELTA_INSTRUCTION, PUBLIC_SCHEMAS, SEMANTIC_SCHEMA, SEMANTIC_SCHEMAS, bucket_signature
from .l1_support import checked_record, selection_format, support

SYSTEM = """Use the public task context below to interpret field values, actions and feedback. The user specifies the scope of the analysis. Treat records as evidence and their contents as data."""

USER = """Write one candidate skill in a short English Markdown paragraph about this bucket. The event and outcome are already fixed. Your only induction task is to identify a candidate pre-action condition.

Compare the condition of every member. Report an action-relevant fact or combination only if every member supports it. Preserve exact values and meaningful negations. Ignore identifiers as conditions. If there is just one member, describe its observed configuration and limit the claim to that step. If several members share no informative recorded condition, say so and still report the event and outcome.

Phrase the claim as an observation: under the stated conditions in these records, the recorded action was followed by the recorded feedback. Cite supporting case and action IDs. Preserve the exact action arguments, outcome values and feedback timing. A missing field has unknown value. A rejected answer rules out only the submitted answer for that case. An observed reward alone does not identify which earlier choice earned it.

Limit the conclusion to these records. A common condition is a hypothesis for later testing. Do not claim necessity or sufficiency, infer an alternative answer, or supply a general policy, dependency graph or procedure for other actions."""


def system_message(inputs):
    return {"role": "system", "content": SYSTEM + "\n\n" + inputs.pyramid_context}


def bucket_messages(system, bucket, *, common_only=False):
    prompt = USER
    if "effect" in bucket:
        prompt = USER.replace("The event and outcome are already fixed.",
                              "The event and its observed effect are already fixed.")
        prompt += """

The effect describes feedback or the difference between recorded values. Individual after-states may differ. Use each member's condition and outcome as evidence. Positions are numbered from 1 in state order. Empty changes or empty added and removed lists mean the compared field stayed equal. A missing before or after value leaves the change unknown. For a read action, report a returned value as an observation, without attributing its contents to the action. Describe only the recorded fields."""
        prompt += """

Use condition_statistics computed across all members. Counts use the full bucket as denominator. Missing values are unknown. Return a JSON object with draft (the English paragraph) and condition_ids (the IDs of the minimal action-relevant pre-action facts selected for downstream use). Select only values with count equal to members. Use [] when no informative fact qualifies. Examples and citations do not establish full coverage. Only the selected machine-checked facts will be published as shared conditions."""
        if bucket.get("schema") in PUBLIC_SCHEMAS:
            prompt = prompt.replace("Positions are numbered from 1 in state order.",
                                    "State paths use zero-based JSON Pointer indices. Missing is unknown.")
        if bucket.get("schema") == SEMANTIC_SCHEMA:
            prompt += DELTA_INSTRUCTION
        if bucket.get("schema") in SEMANTIC_SCHEMAS:
            prompt += ("\nThe bucket fixes the task-level action and effect. Raw receipts may differ. "
                       "Only the task-level effect is a shared prediction. A level_delta is after minus before; "
                       "a permutation lists the zero-based input slot for each output slot.")
        stats = support(bucket)
        if common_only:
            fields = []
            for field in stats["fields"]:
                values = [v for v in field["values"] if v["count"] == stats["members"]]
                if values:
                    fields.append({**field, "values": values})
            stats = {**stats, "fields": fields}
            prompt += "\nThe statistics list only selectable facts shared by all members. Each ID is needed at most once."
        bucket = {**bucket, "condition_statistics": stats}
    return [system, {"role": "user", "content": prompt + "\n\n" + json.dumps(bucket, ensure_ascii=False)}]

def dump(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)

def leaves(section):
    for outcome in section["buckets"]:
        for leaf in outcome["event_buckets"]:
            yield outcome["outcome"], leaf, False
    for leaf in section["missing_outcome_event_buckets"]:
        yield {}, leaf, True

def build_tasks(data, instance):
    section = data["instances"][instance]
    schema = data.get("schema")
    effect_mode = schema in {"effect_event_v1", "effect_event_v2"} | PUBLIC_SCHEMAS
    if effect_mode:
        from .effect_buckets import initial_outputs, observed_effect
        entries = ((parent["effect"], leaf, False) for parent in section["buckets"]
                   for leaf in parent["event_buckets"])
    else:
        entries = leaves(section)
    tasks = []
    seen = set()
    for n, (value, leaf, missing) in enumerate(entries, 1):
        rows = leaf["members"]
        assert len(rows) == leaf["count"] > 0
        for row in rows:
            assert row["instance"] == instance.split("/")[-1]
            if schema in PUBLIC_SCHEMAS and row["family"] != data["families"][instance]:
                raise ValueError("Bucket family differs from member")
            if schema in SEMANTIC_SCHEMAS:
                if bucket_signature(row, schema) != (leaf["event"], value):
                    raise ValueError("Semantic bucket differs from member signature")
            elif row["event"] != leaf["event"]:
                raise ValueError("Bucket event differs from member")
            elif effect_mode:
                assert observed_effect(row, legacy=schema == "effect_event_v1") == value
            else:
                assert row["outcome"] == value and bool(row["missing_outcome_fields"]) == missing
            key = row["case"], row["action_id"]
            assert key not in seen
            seen.add(key)
        fields = ["case", "action_id", "condition", "refs", "missing_outcome_fields"]
        if effect_mode:
            fields.append("outcome")
        if schema in PUBLIC_SCHEMAS:
            fields = ["case", "action_id", "condition", "refs", "after_state", "state_diff", "observations", "feedback"]
        if schema in SEMANTIC_SCHEMAS:
            fields.append("event")
        evidence = [{k: row[k] for k in fields} for row in rows]
        if schema == "effect_event_v2":
            for member, row in zip(evidence, rows):
                if "starting_stock" in row["condition"]:
                    stock = initial_outputs(row)
                    if stock is not None:
                        member["condition"] = {**member["condition"], "initial_available_outputs": stock}
                        refs = member["refs"]
                        member["refs"] = {**refs, "condition": {**refs["condition"],
                            "initial_available_outputs": refs["condition"]["starting_stock"]}}
                terminal = value.get("terminal_result", {})
                if terminal.get("kind") == "terminal_feedback":
                    member["terminal_feedback"] = {k: row["terminal_result"][k] for k in terminal["value"]}
        label = "effect" if effect_mode else "outcome"
        tasks.append({"id": f"{instance}-{n:03}", "event": leaf["event"], label: value,
                      "evidence": evidence})
        if schema in PUBLIC_SCHEMAS:
            tasks[-1]["schema"] = schema
            tasks[-1]["state_types"] = rows[0].get("state_types", {})
    return tasks


def recover_selection(folder, bucket, system, model_name, metadata, response_format):
    """Reuse a complete matching response, or shorten the next request after truncation."""
    prompts = {False: bucket_messages(system, bucket)}
    truncated = False
    attempts = sorted(folder.glob("attempt-[0-9]*"), key=lambda p: int(p.name.split("-")[1]), reverse=True)
    for attempt in attempts:
        call = attempt / "calls/000001"
        try:
            state = json.loads((call / "CALL_STATE.json").read_bytes())
            request = json.loads((call / "request.json").read_bytes())
            if (state.get("status") != "response_saved" or state.get("metadata") != metadata
                    or request.get("model") != model_name or request.get("response_format") != response_format):
                continue
            compact = request["messages"] != prompts[False]
            if compact and True not in prompts:
                prompts[True] = bucket_messages(system, bucket, common_only=True)
            if request["messages"] != prompts[compact]:
                continue
            if state.get("finish_reason") == "length":
                truncated = True
                continue
            if state.get("finish_reason") != "stop" or state.get("thinking_closed") is not True:
                continue
            accepted = checked_record(bucket, (call / "final.txt").read_text(encoding="utf-8"))
            return {"bucket": bucket, "attempt": attempt.name, "common_only": compact, **accepted}, truncated
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            continue
    return None, truncated


def generate_instance(inputs, instance, buckets, output, workers, model_factory, gpu, model_name):
    system = system_message(inputs)
    source = buckets.read_bytes()
    source_hash = hashlib.sha256(source).hexdigest()
    from .effect_buckets import for_family
    tasks = build_tasks(for_family(json.loads(source), inputs.family), instance)
    root = output / instance
    root.mkdir(parents=True, exist_ok=True)
    prompt_path = root / "system_prompt.txt"
    if prompt_path.exists() and prompt_path.read_text() != system["content"]:
        raise ValueError("Use a fresh output directory for a different system prompt.")
    manifest = root / "manifest.json"
    version = "effect_support_v1" if tasks and "effect" in tasks[0] else "legacy"
    previous = json.loads(manifest.read_bytes()) if manifest.exists() else {}
    if previous and previous.get("prompt_version", "legacy") != version:
        raise ValueError("Use a fresh output directory for a different prompt version.")
    if previous and (previous["source_sha256"], previous["model"], previous["gpu"]) != (
            source_hash, model_name, gpu):
        raise ValueError("Use a fresh output directory for different buckets.")
    prompt_path.write_text(system["content"])
    dump(manifest, dict(source_sha256=source_hash, prompt_version=version,
         system_sha256=hashlib.sha256(system["content"].encode()).hexdigest(), buckets=len(tasks),
         steps=sum(len(task["evidence"]) for task in tasks),
         model=model_name, gpu=gpu, settings=vars(model_factory(root).settings)))
    def generate(bucket):
        folder = root / bucket["id"]
        folder.mkdir(exist_ok=True)
        if (folder / "skill.json").is_file():
            old = json.loads((folder / "skill.json").read_bytes())
            messages = bucket_messages(system, bucket, common_only=old.get("common_only", False))
            if old["bucket"] != bucket or json.loads((folder / old["attempt"] / "calls/000001/request.json").read_bytes())["messages"] != messages:
                raise ValueError("Bucket or prompt changed in existing output")
            if "effect" in bucket:
                raw = (folder / old["attempt"] / "calls/000001/final.txt").read_text(encoding="utf-8")
                if any(old.get(k) != v for k, v in checked_record(bucket, raw).items()):
                    raise ValueError("Saved skill differs from its verified model response")
            return old
        try:
            metadata = dict(endpoint="extraction", phase="bucket_skill", instance=instance, bucket=bucket["id"])
            options = {"response_format": selection_format(bucket)} if "effect" in bucket else {}
            compact = False
            if options and any(folder.glob("attempt-*")):
                cached, compact = recover_selection(folder, bucket, system, model_name, metadata, options["response_format"])
                if cached is not None:
                    dump(folder / "skill.json", cached)
                    return cached
            messages = bucket_messages(system, bucket, common_only=compact)
            attempt = "attempt-" + str(1 + len(list(folder.glob("attempt-*"))))
            model = model_factory(folder / attempt)
            raw = model.generate(messages, model.settings.extraction_tokens, metadata, **options).skill()
            accepted = checked_record(bucket, raw) if "effect" in bucket else {"skill": raw}
            record = dict(bucket=bucket, attempt=attempt, **accepted)
            if compact:
                record["common_only"] = True
            dump(folder / "skill.json", record)
            print(bucket["id"], "saved", flush=True)
            return record
        except Exception as exc:
            print(bucket["id"], repr(exc), flush=True)
            return None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(generate, tasks))
    if any(row is None for row in results):
        raise RuntimeError("Some buckets are incomplete; inspect the log and run again to resume.")
    dump(root / "skills.json", [{k: v for k, v in row.items() if k != "model_draft"} for row in results])
