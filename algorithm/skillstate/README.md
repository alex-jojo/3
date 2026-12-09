# SkillState effect and event pipeline

See [Python replay](python_replay/) for the versioned pipeline that uses structured model predictions and Python verdicts.

The input is the public training trajectory rendered by the benchmark's `FamilyInputs`. Projection, state comparison, grouping and the coverage audit use Python. For each L1 bucket, Python counts all observed pre-action condition values and missing entries. The author model uses those counts and the member records to write the L1 card. L2 receives the model's original paragraph. L2 proposes rules and judges applicability, then Python compares predictions with the observed channels.

Every L2 proposal and reflection receives the full L1 skill text for each bucket
in the instance. Proposals pair each skill with its recorded event, effect and
pre-action state counts.

## Prepare public training evidence

Run from the algorithm checkout, with [alex-jojo/bench](https://github.com/alex-jojo/bench) installed in the same Python environment. The benchmark catalog contains 16 environments with 12 instances each. Keep the family in every instance identifier, since the ledger and railway both use R01 through R12.

```sh
python -m pip install -e /path/to/bench
python -m algorithm.skillstate.prepare_suite runs/effects
python -m algorithm.skillstate.python_triples --family dependency --instance R01 --out ledger.jsonl
python -m algorithm.skillstate.effect_buckets ledger.jsonl ledger-buckets.json
```

Each public action produces one `public_action_v3` row. Automatic end checks are attached to the last action. Source pointers reference keys in the indexed public trajectory. [public_steps.py](public_steps.py) maps public inputs, immediate receipts and terminal results into the following channels.

- `state_diff` describes comparisons between recorded state values. JSON Pointer paths use zero-based array indices. The six operations are `changed`, `added`, `removed`, `unchanged`, `missing_before` and `missing_after`. Complete snapshots establish key absence. An omitted field in a partial receipt has unknown value. Explicit JSON null is a value.
- `observations` stores returned information, including inventory reads. A read can occur alongside a separately observed state transition.
- `feedback` stores immediate and terminal outcomes with their timing. A final reward is attached once. A classification submission can have feedback alone.

The [diff engine](state_diff.py) compares objects recursively, preserves the order and multiplicity of sequences, and supports declared sets and bit sequences. Use the public input mappings to describe new receipt layouts and collection types. Unknown receipt values remain observations. Unrecognized envelope paths appear in the audit. The raw pre-action and after-state values stay with each member. The `task_effect_event_v5` buckets group within each instance by task effect and semantic action. Members retain the original action, complete state difference, observations, feedback and source references. [task_effects.py](task_effects.py) defines the following profiles.

- Boolean uses the submitted label and correctness. Gift-box uses the tool, item, immediate reward and any reported terminal success. Successful and failed seals form separate buckets even when their rewards match. Regenerate older gift-box buckets from their public action rows before running L1 and L2 in a fresh output directory.
- Board uses the button and changed bits. Tank uses the valve and the signed change at each tank. Queue editor uses the key and the zero-based input positions in output order. Railway uses the key and added or removed tracks.
- Dependency uses the operation and output additions or removals. Inventory reads use the returned stock. A first reported inventory without a baseline remains a snapshot. Submission uses the reported success or correctness. A matching work-order ID stays in the evidence. A misdirected argument stays in the action key.
- Meeting room keeps the device and requested setting. Onboarding keeps the section and submitted field names, representing an exact match to its public reference by field name. Supplier review keeps the check or report decision and submitted checks, binds evidence IDs to their prior inspections, and preserves duplicate checks. These interactive tasks retain immediate reward and reported terminal success. Supplier inspections also retain the returned finding.

Multi-select and dependency buckets include comparable changes from public state receipts. Set changes describe the members added or removed. Changes to numeric call budgets and work units use a signed delta, so the same action can share a bucket at different resource levels. Replay checks these effects against each member. A missing side leaves the field unknown. Read receipts and terminal feedback retain their separate channels.

L1 compares pre-action conditions inside each group. L2 matches rules to the same semantic event and scores the group's task effect. Raw member receipts remain available when reviewing a disagreement.

`runs/effects/input-summary.json` reports training cases, actions, buckets, missing state fields, unmapped paths and separately verifiable state, observation and feedback counts per family/instance. It also reports singleton buckets, buckets spanning multiple cases, and actions with a verifiable task effect after applying the profile. Model performance requires a separate evaluation.

## Synthesize a skill

Supply a local vLLM server serving Qwen3-8B with a 32,768-token context.

```sh
python -m algorithm.skillstate.synthesize_skills P01 --gpu 3 --port 19213 \
  --buckets runs/effects/state_prediction/P-buckets.json --output runs/synthesis
```

L1 and L2 outputs use `L1/<family>/<instance>/` and `L2/<family>/<instance>/` for v3 through v5. To reuse L1 cards, pass the directory containing `<instance>/skills.json` via `--l1-root`. Use a fresh output directory for new inputs. Previously generated buckets use their original effect profile. Regenerate buckets from the public action rows to train with v5.

L2 replay reports a verdict per observed channel and one verdict per action. A channel without testable evidence remains unknown. Missing state scopes are excluded from state comparisons. A contradiction on an observed channel is a conflict. Action support requires agreement on all testable channels. Replay uses the pre-action condition and event, hiding the submitted label for label decisions.

```sh
python -m unittest discover -s algorithm/skillstate -t .
```
