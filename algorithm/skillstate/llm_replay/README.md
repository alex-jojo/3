# SkillState with direct LLM replay

This variant shares public input projection, model-authored L1 cards, candidate policy format
and model settings with `../python_replay`. Each verification call presents one
candidate rule (condition, event, predicted outcome) and one public training
action (pre-action facts, concrete event, observed outcome and available
feedback). Semantic buckets also supply the task-level event and effect.
The judge returns, for example,

```json
{"rule_id":"R1","verdict":"conflict","reason":"The gift-wrap condition held. Packing earned 0, while the rule predicted 1."}
```

* **support** means the record exercises the rule and establishes its prediction.
* **conflict** means the record exercises the rule and contradicts its prediction.
* **unknown** covers events outside the rule's scope, false or undecidable
  conditions, and insufficient evidence about the predicted outcome.

Each round checks every rule against every record, including actions in other
buckets. With R rules and N actions, a fresh round makes R × N judge calls
before retries. Each pair is independent of competing rules and priorities.
Python validates the ID, verdict and nonblank reason, records the response, and
counts the three labels per rule. Invalid responses are retried up to two
times. An exhausted retry fails the run. A resumed run reuses validated results.

## Run from the repository root

Use the benchmark environment and a local vLLM endpoint serving Qwen3-8B
with a 32,768-token context. Existing buckets and their corresponding L1
cards can be reused. Choose a separate output directory for this variant.

```sh
python -m algorithm.skillstate.python_replay.prepare_suite runs/replay-inputs
python -m algorithm.skillstate.llm_replay.synthesize_skills GB01 \
  --family multi_select --gpu 3 --port 19213 \
  --buckets runs/replay-inputs/multi_select/GB-buckets.json \
  --output runs/llm-replay-gb01
```

To reuse L1, add `--l1-root PATH` where `PATH/GB01/skills.json` exists.
Set `--max-reflections 0` for a single proposal and replay.

## Inspect the run

For public action buckets, open
`L2/<family>/<instance>/round-*/verification.json` inside the output directory.
Legacy effect buckets omit the family component.

* `records[].assessments` contains the model's verdict and reason for every rule.
* `rule_counts[rule_id]` contains support, conflict and unknown counts, which
  sum to the number of records for that rule.
* `counts` counts records for round selection. Any conflict counts the record
  as conflict. Otherwise any support counts it as support. Remaining records,
  including those checked against an empty policy, count as unknown.

Every proposal and reflection receives the full L1 skill text for each bucket.
Reflection also uses the judgments and original public trajectories.
Candidate selection ranks record support descending, conflict ascending,
then round ascending. Event-local repairs reuse the selected rules' assessments
on **all** records. `selection.json` identifies the selected candidate and
`SKILL.md` contains its rendered policy. For a repaired candidate, inspect
`selected-verification.json`. These counts measure public training evidence.

```sh
python -m unittest algorithm.skillstate.llm_replay.test_replay
```
