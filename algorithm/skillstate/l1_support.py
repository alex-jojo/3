"""Count recorded pre-action facts and verify claims before publishing a bucket skill."""
import json
from .task_effects import PUBLIC_SCHEMAS
from collections import Counter


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def flatten(obj, path=()):
    for name, value in obj.items():
        key = (*path, name)
        if isinstance(value, dict):
            yield from flatten(value, key)
        else:
            yield key, value


def support(bucket):
    rows = [dict(flatten(e["condition"])) for e in bucket["evidence"]]
    fields = []
    def add(label, values):
        counts = Counter(encode(v) for v in values if v is not None)
        fields.append({"field": label, "missing": len(rows) - sum(counts.values()),
                       "values": [{"id": f"f{len(fields)+1}v{n}", "value": json.loads(v), "count": count}
                                  for n, (v, count) in enumerate(sorted(counts.items()), 1)]})

    public = bucket.get("schema") in PUBLIC_SCHEMAS
    for path in sorted(set().union(*(r.keys() for r in rows))):
        label = ".".join(path)
        values = [r.get(path) for r in rows]
        add(label, values)
        if any(isinstance(v, str) and "\n" in v for v in values):
            lines = [set(v.splitlines()) if isinstance(v, str) else None for v in values]
            for line in sorted({line for entry in lines if entry for line in entry if line.strip()}):
                add(f"{label} contains line {encode(line)}",
                    [line in entry if entry is not None else None for entry in lines])
        lists = [v for v in values if isinstance(v, list)]
        if lists:
            items = {encode(item) for v in lists for item in v}
            if "item" in bucket["event"]:
                items.add(encode(bucket["event"]["item"]))
            for item in sorted(items):
                add(f"{label} contains {item}", [
                    any(encode(x) == item for x in v) if isinstance(v, list) else None for v in values])
        pointer = "/" + "/".join(k.replace("~", "~0").replace("/", "~1") for k in path[1:])
        indexed = public and path[0] == "state" and (bucket["state_types"].get(pointer) == "bits"
                                                      or lists and bucket["state_types"].get(pointer) != "set")
        if indexed:
            sequences = [v if isinstance(v, (str, list)) else [] for v in values]
            for pos in range(max(map(len, sequences), default=0)):
                add(f"{label}[{pos}]", [v[pos] if pos < len(v) else None for v in sequences])
        elif not public and path == ("colors",):
            for pos in range(max((len(v) for v in values if isinstance(v, str)), default=0)):
                add(f"{label}[position {pos + 1}]", [
                    v[pos] if isinstance(v, str) and pos < len(v) else None for v in values])
    return {"members": len(rows), "fields": fields}


def selection_format(bucket):
    stats = support(bucket)
    eligible = [v["id"] for f in stats["fields"] for v in f["values"] if v["count"] == stats["members"]]
    choices = {"type": "array", "items": {"type": "string"}}
    if eligible:
        choices["items"]["enum"] = eligible
    else:
        choices["maxItems"] = 0
    schema = {"type": "object", "properties": {"draft": {"type": "string"}, "condition_ids": choices},
              "required": ["draft", "condition_ids"], "additionalProperties": False}
    return {"type": "json_schema", "json_schema": {"name": "bucket_skill", "schema": schema}}


def checked_record(bucket, raw):
    result = json.loads(raw)
    draft, ids = result["draft"], result["condition_ids"]
    if not isinstance(draft, str) or not draft.strip() or not isinstance(ids, list):
        raise ValueError("Expected a nonempty draft and a list of condition IDs")
    stats = support(bucket)
    n = stats["members"]
    common = {v["id"]: f"{f['field']} = {encode(v['value'])}" for f in stats["fields"]
              for v in f["values"] if v["count"] == n}
    if any(not isinstance(i, str) or i not in common for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Selected conditions must be distinct recorded facts with full bucket support")
    conditions = ", ".join(common[i] for i in ids)
    scope = f"The selected pre-action facts held in {n}/{n} records: {conditions}." if ids else (
        "No informative shared pre-action fact was selected.")
    skill = f"{scope} In these {n} records, event {encode(bucket['event'])} had recorded effect {encode(bucket['effect'])}."
    return {"skill": skill, "model_draft": draft, "condition_ids": ids,
            "validated_members": n}
