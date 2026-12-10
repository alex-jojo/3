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

The global baseline checks every rule against every record, including actions in other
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

## Event-conditioned L2 library

For interactive GB, PR, MR and OL tasks, the action groups are `pack`, `inspect`,
`set_device` and `write_section`, respectively. Bucket files retain the public
closing steps under `completion_steps` on each instance. New L1 prompts include
the outcomes of their members' training cases. L2 proposals and reflections
receive the instance's case outcomes, including cases that ended immediately.
Replay counts cover the grouped actions. When reusing an older bucket file or
L1 library, the loader skips closing-action cards and preserves the IDs of the
retained cards.

Dependency tasks keep public protocol receipts as evidence for the processing
actions in the same work order. CU skips inspection and installation submission.
FP skips inspection and publication. Grouped-ledger R also skips aggregation,
whose input and output are public. W skips inspection and local output
handoffs. Product acceptance and delivery remain learnable. When an archived W
card combines local handoffs and product orders, only the affected card is
regenerated from the retained records under `L1-rebuilt`.

`algorithm.skillstate.llm_replay.synthesize_event_l2` uses the same bucket and L1
formats as the global entry point. From the repository root in the installed
benchmark environment, run GB01 with an existing Qwen3-8B vLLM service. Set
`L1_ROOT` to the directory containing `GB01/skills.json`.

```sh
python -m algorithm.skillstate.llm_replay.synthesize_event_l2 GB01 \
  --family multi_select --buckets runs/replay-inputs/multi_select/GB-buckets.json \
  --l1-root "$L1_ROOT" --gpu 3 --port 19213 --workers 2 --output runs/event-l2-gb01
```

Omit `--l1-root` to generate L1 cards. The input cases must belong to the
published training split. Each proposal sees the group's L1 texts and all its
pre-action state, event, and effect triples, with multiplicities. Semantic
buckets group by the task event and retain the concrete actions. Every rule/action pair appears in the report. The event-conditioned run records a clear
literal action or argument mismatch as `unknown` with `source: literal_event_prefilter`.
A single LLM call checks applicability and outcome for each remaining pair, including
wildcards, ambiguous bindings and normalized events that differ from the raw action.
The event-conditioned judge returns `applies` (`yes`, `no`, `unknown`) and `verdict` in
that call. Record counts use the transitive `overrides` graph. An applicable rule
shadows lower-priority rules even if its outcome is unknown. If a higher-priority
rule's applicability is uncertain and could change the decision, the record can be
`unknown`. Each assessment retains its independent verdict and `overridden_by` for
diagnosis. Rule counts include shadowed verdicts. Selection uses effective record counts.
`verification.json` records the logical pair count, prefiltered unknowns and model pairs
under `replay_pairs`. Use a fresh output directory when switching replay protocols.
Reflections receive action-local
failure evidence and changes in support for each rule and record. Set
`--max-reflections 0` for one proposal and its replay, or use the default of three
reflections. The highest record support wins, followed by fewest conflicts and
earliest round. Each family exports one complete model candidate, including its
own unresolved items.

The instance manifest lists group membership and each selected candidate's
`round-N/candidate/result.json`. Each group also contains `selected-policy.json`,
`selected-verification.json`, `SKILL.md` and `cost.json`. Costs report cumulative
API attempts, reported token usage, logical replay pairs, and cache hits in the
current invocation. Resume with identical inputs and an identical model
configuration using the same output directory. Give the global baseline a
separate output directory.

The packager concatenates the selected family skills in stable key order. Pass
the resulting file directly to the shared evaluator. GB01 uses the default
interactive protocol. Set `SOLVER_URL` and `SOLVER_MODEL` for the test model.

```sh
LIB=runs/event-l2-gb01/L2/multi_select/GB01
python -m skill_experiments eval multi_select GB01 skill_state \
  --skill-file "$LIB/SKILL_LIBRARY.md" --base-url "$SOLVER_URL" \
  --model "$SOLVER_MODEL" --out runs/eval-gb01-event-l2
```

For the L1 control use `$LIB/L1_LIBRARY.md`, and for the global control use the
original global `SKILL.md`, each with method `skill_state` and a separate `--out`.
For the no-skill control use method `direct` and omit `--skill-file`. Keep the
solver, action budget, and test cases identical across runs.

```sh
python -m unittest algorithm.skillstate.llm_replay.test_event_l2 algorithm.skillstate.llm_replay.test_replay
```
