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

The v8 LLM library groups records by the complete recorded action, including its
arguments. For example, `click(E)` and `click(F)` have separate rules, and all
recorded states for `click(E)` feed the same rule. Bucket files retain the public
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
pre-action state, event, and effect triples, with multiplicities. When an L1
bucket normalizes several concrete actions, each action receives the records
for its own arguments. For dependency tasks, a call addressed to the current work
order uses a reference to `opening.initial.work_order_id` in the rule. Replay keeps
each recorded call and its original order ID. For OL `write_section`, a field
copied from the current work order uses `{"reference": "field"}` in the rule.
The section, field names and mismatched values remain literal. Replay verifies
each original call with its recorded values. When a group uses only part of an L1
card, its proposal and reflection include the source and group counts and the
group's record IDs. Solver-facing citations report the group's share of that card.
Every candidate contains exactly one rule for that action.
Its branches contain a pre-action condition, a predicted effect and supporting
bucket IDs. For classification each observed label submission is an action.
A judge checks the complete rule against one matching triple per logical call.
The event-conditioned judge returns `applies` (`yes`, `no`, `unknown`) and `effect`
(`match`, `contradiction`, `unknown`), with a separate reason and record evidence
pointers for each. The decoder offers separate lists of existing, non-null paths
in this triple for the two findings. The validator resolves the chosen pointers.
If the final retry still fails citation validation, the pair is cached as
`unknown` with the validation error in its reasons and attempt receipt.
Transport failures and other validation errors follow the usual retry policy. A decisive
applicability judgment requires action or pre-action evidence. A decisive effect judgment
requires applicability and outcome evidence. Python derives the pair verdict from these
findings. Each assessment records the matching branch number, or null for an
uncovered or ambiguous state. Replay returns unknown when multiple conditions
hold. Reflections revise the branches of that same action using the replay
findings, failed triples and regressions. Each revision is replayed on all its
training triples. The default allows the initial replay and up to three further
revisions and replays. Set `--max-reflections 0` for the initial replay alone.
Selection favors the most supported records, then the fewest conflicts, then
the earliest round. Before publication, a branch with an outstanding counterexample
retains its condition and its predicted effect is marked unknown. Other branches
remain usable. Use a fresh output directory when switching protocols.

The instance manifest lists group membership and each selected candidate's
`round-N/candidate/result.json`. Each group also contains `selected-policy.json`,
`selected-verification.json`, `operational-policy.json`, `withheld-branches.json`,
`SKILL.md` and `cost.json`. The operational policy is the one rendered for the solver;
the withheld-branch receipt records the training record IDs. Costs report cumulative
API attempts, reported token usage, logical replay pairs, and cache hits in the
current invocation. Resume with identical inputs and an identical model
configuration using the same output directory. Give the global baseline a
separate output directory.

For a full v8 suite, stage public bucket files under `RUN_DIR/inputs/<family>/`
and any archived L1 cards under `RUN_DIR/l1/<family>/<instance>/skills.json`.
Generate the dispatcher's `plan.json` with:

```sh
python -m algorithm.skillstate.llm_replay.prepare_event_suite RUN_DIR
```

The planner checks all 192 family-qualified instances, counts their v8 action
groups, and assigns GB01 to the same generation path as the other instances.
Planning reads public training data and checks held-out coverage without calling
a model. The 154 dispatcher uses one solver instance at a time with up to twelve
concurrent cases on physical GPU 0.

For the 154 worker layout, stage this checkout as `RUN_DIR/runtime` and copy
the Python scripts from [dispatch](dispatch/) into `RUN_DIR`. In the benchmark
environment, run `python parallel154.py N` from the run directory on each
assigned generation lane (N = 1–6, Qwen3-8B port 19210 + N). Lane 0 evaluates
finished libraries using the Qwen3-4B service on port 19230. Each lane writes
its job receipts under `jobs/<family>/<instance>/`.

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
